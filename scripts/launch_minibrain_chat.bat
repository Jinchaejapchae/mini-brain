@echo off
setlocal enabledelayedexpansion
set "SCRIPT_DIR=%~dp0"
for %%I in ("%SCRIPT_DIR%..") do set "REPO_DIR=%%~fI"
set "RUST_BIN=%REPO_DIR%\rust\target\release\minibrain-rs.exe"
if "%MINIBRAIN_PORT%"=="" (set "PORT=8787") else (set "PORT=%MINIBRAIN_PORT%")
set "MODEL=%~1"

if not exist "%RUST_BIN%" (
  echo [MiniBrain] Building release Rust runtime...
  cargo build --release --manifest-path "%REPO_DIR%\rust\Cargo.toml"
  if errorlevel 1 exit /b 1
)

if "%MODEL%"=="" (
  for /f "delims=" %%F in ('dir /b /o-d "%REPO_DIR%\runs\*.gguf" 2^>nul') do (
    if "!MODEL!"=="" set "MODEL=%REPO_DIR%\runs\%%F"
  )
)

if "%MODEL%"=="" (
  echo [MiniBrain] No .gguf model found in "%REPO_DIR%\runs\".
  echo Pass a model path: launch_minibrain_chat.bat path\to\model.gguf
  pause
  exit /b 1
)

echo [MiniBrain] Opening http://127.0.0.1:%PORT%/ with "%MODEL%"
start "" "http://127.0.0.1:%PORT%/"
"%RUST_BIN%" serve --model "%MODEL%" --host 127.0.0.1 --port %PORT%
