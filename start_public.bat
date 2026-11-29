@echo off
rem Chay web cong khai tu may nay: server (port 8080) + Cloudflare Tunnel + deploy giao dien Vercel.
rem Moi lan chay, Cloudflare cap mot dia chi tam thoi moi, nen script tu deploy lai Vercel voi dia chi do.
rem Can: .venv-web (hoac python), cloudflared, node (npx vercel da dang nhap).
rem Dong cac cua so "Cashew server" va "Cashew tunnel" la web ngung nhan dien.
setlocal EnableExtensions
chcp 65001 >nul
set "ROOT=%~dp0"
set "PY=%ROOT%.venv-web\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
set "CF=cloudflared"
where cloudflared >nul 2>nul
if errorlevel 1 set "CF=%USERPROFILE%\bin\cloudflared.exe"
if not "%CF%"=="cloudflared" if not exist "%CF%" (
  echo [LOI] Khong tim thay cloudflared. Cai dat: https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/downloads/
  goto :end
)
set "LOG=%TEMP%\cashew_tunnel.log"
set "VERCEL_NAME=cashew-leaf-diagnosis"

echo [1/4] Khoi dong server nhan dien (cong 8080)...
powershell -NoProfile -Command "try { Invoke-WebRequest -UseBasicParsing -TimeoutSec 3 http://127.0.0.1:8080/api/health | Out-Null; exit 0 } catch { exit 1 }"
if errorlevel 1 (
  start "Cashew server" cmd /k ""%ROOT%run_app.bat""
) else (
  echo       Server da chay san, dung lai.
)
echo       Dang cho server nap mo hinh (co the 1-2 phut)...
powershell -NoProfile -Command "for($i=0;$i -lt 90;$i++){ try { Invoke-WebRequest -UseBasicParsing -TimeoutSec 3 http://127.0.0.1:8080/api/health | Out-Null; exit 0 } catch { Start-Sleep 3 } }; exit 1"
if errorlevel 1 (
  echo [LOI] Server khong len duoc. Xem cua so "Cashew server".
  goto :end
)

echo [2/4] Mo duong ham Cloudflare...
taskkill /f /im cloudflared.exe >nul 2>nul
del "%LOG%" >nul 2>nul
start "Cashew tunnel" /min cmd /c ""%CF%" tunnel --url http://127.0.0.1:8080 --no-autoupdate 2> "%LOG%""
set "URL="
for /f "usebackq delims=" %%U in (`powershell -NoProfile -Command "for($i=0;$i -lt 60;$i++){ if(Test-Path '%LOG%'){ $m=Select-String -Path '%LOG%' -Pattern 'https://[a-z0-9-]+\.trycloudflare\.com' | Select-Object -First 1; if($m){ $m.Matches[0].Value; exit 0 } }; Start-Sleep 1 }"`) do set "URL=%%U"
if not defined URL (
  echo [LOI] Khong lay duoc dia chi tu Cloudflare. Xem %LOG%
  goto :end
)
echo       Dia chi API: %URL%

echo [3/4] Kiem tra duong ham...
powershell -NoProfile -Command "for($i=0;$i -lt 20;$i++){ try { Invoke-WebRequest -UseBasicParsing -TimeoutSec 5 '%URL%/api/health' | Out-Null; exit 0 } catch { Start-Sleep 2 } }; exit 1"
if errorlevel 1 (
  echo [LOI] Dia chi %URL% chua truy cap duoc tu ngoai.
  goto :end
)

echo [4/4] Deploy giao dien len Vercel...
"%PY%" "%ROOT%deploy\prepare.py" --api-url %URL%
if errorlevel 1 goto :end
pushd "%ROOT%deploy\_build\vercel"
call npx --yes vercel deploy --prod --yes --name %VERCEL_NAME%
popd

echo.
echo ================================================================
echo  XONG. Web: https://%VERCEL_NAME%.vercel.app
echo  Giu mo 2 cua so "Cashew server" va "Cashew tunnel" khi can dung web.
echo ================================================================
:end
if not defined NOPAUSE pause
endlocal
