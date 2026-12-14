@echo off
setlocal enabledelayedexpansion
set "SCRIPT_DIR=%~dp0"
for %%I in ("%SCRIPT_DIR%..") do set "REPO_DIR=%%~fI"
set "RUST_BIN=%REPO_DIR%\rust\target\release\minibrain-rs.exe"
if "%MINIBRAIN_PORT%"=="" (set "PORT=8787") else (set "PORT=%MINIBRAIN_PORT%")
if "%MINIBRAIN_PEERS%"=="" (set "PEERS_JSON=%REPO_DIR%\minibrain.peers.json") else (set "PEERS_JSON=%MINIBRAIN_PEERS%")
set "MODEL=%~1"

if not exist "%RUST_BIN%" (
  echo [MiniBrain] Building release Rust runtime...
  cargo build --release --manifest-path "%REPO_DIR%\rust\Cargo.toml"
  if errorlevel 1 exit /b 1
)

if "%MODEL%"=="" (
  if exist "%REPO_DIR%\runs\mid_ko_chat_q4.gguf" set "MODEL=%REPO_DIR%\runs\mid_ko_chat_q4.gguf"
)
if "%MODEL%"=="" (
  if exist "%REPO_DIR%\runs\low_ko_chat_q4.gguf" set "MODEL=%REPO_DIR%\runs\low_ko_chat_q4.gguf"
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

if not exist "%PEERS_JSON%" (
  echo [MiniBrain] Detecting local agent peers ^> "%PEERS_JSON%"
  "%RUST_BIN%" peers init --out "%PEERS_JSON%"
)

echo [MiniBrain] Opening http://127.0.0.1:%PORT%/ with "%MODEL%"
echo [MiniBrain] Peers: "%PEERS_JSON%"
start "" "http://127.0.0.1:%PORT%/"
"%RUST_BIN%" serve --model "%MODEL%" --peers "%PEERS_JSON%" --host 127.0.0.1 --port %PORT%
