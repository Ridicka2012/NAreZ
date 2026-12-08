@echo off
REM Отправка видео в проект на Windows: перетащи файл видео НА этот .bat (или запусти и вставь путь).
REM Скрипт сожмёт видео, порежет на части по 24 МБ и откроет папку + сайт GitHub.
setlocal enabledelayedexpansion
chcp 65001 >nul
title Отправка видео для нарезки

set "SRC=%~1"
if "%SRC%"=="" (
  echo Перетащи файл видео в это окно и нажми Enter.
  set /p SRC=Путь к видео: 
)
set "SRC=%SRC:"=%"
if not exist "%SRC%" (
  echo.
  echo [ОШИБКА] Файл не найден: %SRC%
  pause
  exit /b 1
)

set "WORK=%~dp0send_upload"
if not exist "%WORK%" mkdir "%WORK%"

REM --- ищем ffmpeg
where ffmpeg >nul 2>&1
if errorlevel 1 (
  echo.
  echo [ОШИБКА] Не найден ffmpeg.
  echo Установи его одной командой в PowerShell:
  echo     winget install Gyan.FFmpeg
  echo Потом запусти этот файл ещё раз.
  pause
  exit /b 1
)

echo.
echo [1/2] Сжимаю видео до 720p (это займёт несколько минут)...
ffmpeg -y -hide_banner -loglevel warning -i "%SRC%" -vf "scale=-2:720,format=yuv420p" -c:v libx264 -preset veryfast -crf 29 -c:a aac -b:a 64k -ac 1 -movflags +faststart "%WORK%\source.mp4"
if errorlevel 1 (
  echo [ОШИБКА] Не удалось сжать видео.
  pause
  exit /b 1
)

echo.
echo [2/2] Режу на части по 24 МБ...
powershell -NoProfile -Command ^
  "$src='%WORK%\source.mp4'; $mb=(Get-Item $src).Length/1MB; Remove-Item '%WORK%\part_*' -ErrorAction SilentlyContinue; if ($mb -le 24) { Copy-Item $src '%WORK%\part_00' } else { $fs=[IO.File]::OpenRead($src); $buf=New-Object byte[] (24MB); $i=0; while (($n=$fs.Read($buf,0,$buf.Length)) -gt 0) { $name='%WORK%\part_{0:00}' -f $i; [IO.File]::WriteAllBytes($name, $buf[0..($n-1)]); $i++ }; $fs.Close() };"

echo.
echo ГОТОВО. Сейчас откроются папка с файлами и сайт GitHub.
timeout /t 2 >nul
start "" "%WORK%"
start "" "https://github.com/new?name=gta6-raw"

echo.
echo Дальше:
echo   1. На сайте GitHub: имя gta6-raw, выбери Public, нажми Create repository
echo   2. В репозитории: Add file - Upload files
echo   3. Перетащи туда ВСЕ файлы part_* из открытой папки
echo   4. Нажми Commit changes
echo   5. Напиши в чат:  готово, ТВОЙ-ЛОГИН/gta6-raw
echo.
pause
