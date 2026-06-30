@echo off
echo Starting LUCIFER Platform...

REM Kill any existing python servers on port 8080
for /f "tokens=5" %%a in ('netstat -aon ^| findstr ":8080"') do taskkill /F /PID %%a >nul 2>&1

REM Start Python HTTP server in background
start "LUCIFER Server" /MIN cmd /c "python -m http.server 8080 && pause"

REM Wait for it to start
timeout /t 2 /nobreak >nul

echo Server started on port 8080
echo Starting Cloudflare tunnel...

REM Start cloudflare tunnel and capture URL
npx cloudflared tunnel --url http://localhost:8080

pause
