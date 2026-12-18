@echo off
setlocal enabledelayedexpansion
set "SCRIPT_DIR=%~dp0"
for %%I in ("%SCRIPT_DIR%..") do set "REPO_DIR=%%~fI"
set "RUST_BIN=%REPO_DIR%\rust\target\release\minibrain-rs.exe"
if "%MINIBRAIN_PORT%"=="" (set "PORT=8787") else (set "PORT=%MINIBRAIN_PORT%")
if "%MINIBRAIN_PEERS%"=="" (set "PEERS_JSON=%REPO_DIR%\minibrain.peers.json") else (set "PEERS_JSON=%MINIBRAIN_PEERS%")
if not defined MINIBRAIN_BOARD (set "BOARD_FILE=%REPO_DIR%\minibrain.board.json") else (set "BOARD_FILE=%MINIBRAIN_BOARD%")
if defined BOARD_FILE set "BOARD_FILE=%BOARD_FILE:"=%"
if not defined MINIBRAIN_DISTILL (set "DISTILL_FILE=%REPO_DIR%\data\distill\collected.jsonl") else (set "DISTILL_FILE=%MINIBRAIN_DISTILL%")
if defined DISTILL_FILE set "DISTILL_FILE=%DISTILL_FILE:"=%"
if not defined MINIBRAIN_AUTO_SHUTDOWN (set "AUTO_SHUTDOWN=1") else (set "AUTO_SHUTDOWN=%MINIBRAIN_AUTO_SHUTDOWN%")
set "MODEL=%~1"

rem Build on first run, and rebuild whenever Rust sources changed (e.g. after git pull),
rem so server fixes take effect. cargo returns immediately when nothing changed.
where cargo >nul 2>nul
if errorlevel 1 (
  if not exist "%RUST_BIN%" (
    echo [MiniBrain] cargo not found on PATH. Install Rust from https://rustup.rs
    exit /b 1
  )
  echo [MiniBrain] WARNING: cargo not found; using the existing binary without checking for updates.
) else (
  echo [MiniBrain] Checking release Rust runtime is up to date...
  cargo build --release --manifest-path "%REPO_DIR%\rust\Cargo.toml"
  if errorlevel 1 (
    if not exist "%RUST_BIN%" exit /b 1
    echo [MiniBrain] WARNING: rebuild failed ^(is an older MiniBrain still running?^). Close it and run this launcher again so the new build is used.
    exit /b 1
  )
)

if "%MODEL%"=="" (
  if exist "%REPO_DIR%\runs\mid_ko_chat_personal_q8.gguf" set "MODEL=%REPO_DIR%\runs\mid_ko_chat_personal_q8.gguf"
)
if "%MODEL%"=="" (
  if exist "%REPO_DIR%\runs\mid_ko_chat_q8.gguf" set "MODEL=%REPO_DIR%\runs\mid_ko_chat_q8.gguf"
)
if "%MODEL%"=="" (
  if exist "%REPO_DIR%\runs\mid_ko_chat_q4.gguf" set "MODEL=%REPO_DIR%\runs\mid_ko_chat_q4.gguf"
)
if "%MODEL%"=="" (
  if exist "%REPO_DIR%\runs\mid_ko\minibrain-mid-ko-q8_0.gguf" set "MODEL=%REPO_DIR%\runs\mid_ko\minibrain-mid-ko-q8_0.gguf"
)
if "%MODEL%"=="" (
  if exist "%REPO_DIR%\runs\mid_ko\minibrain-mid-ko-q4_0.gguf" set "MODEL=%REPO_DIR%\runs\mid_ko\minibrain-mid-ko-q4_0.gguf"
)
if "%MODEL%"=="" (
  if exist "%REPO_DIR%\runs\low_ko_chat_q4.gguf" set "MODEL=%REPO_DIR%\runs\low_ko_chat_q4.gguf"
)
if "%MODEL%"=="" (
  if exist "%REPO_DIR%\runs\low_ko_sft_q4.gguf" set "MODEL=%REPO_DIR%\runs\low_ko_sft_q4.gguf"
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
if not defined MINIBRAIN_VAULT (set "VAULT_DIR=") else (set "VAULT_DIR=%MINIBRAIN_VAULT%")
if defined VAULT_DIR set "VAULT_DIR=%VAULT_DIR:"=%"
if "%VAULT_DIR%"=="" (
  if exist "%REPO_DIR%\vault\" set "VAULT_DIR=%REPO_DIR%\vault"
)
if "%VAULT_DIR%"=="" (
  if exist "%USERPROFILE%\vault\" set "VAULT_DIR=%USERPROFILE%\vault"
)
set "VAULT_ARGS="
if not "%VAULT_DIR%"=="" (
  if exist "%VAULT_DIR%\" (
    echo [MiniBrain] Vault: "%VAULT_DIR%"
    set VAULT_ARGS=--vault "%VAULT_DIR%"
  )
)
set "BOARD_ARGS="
if not "%BOARD_FILE%"=="" (
  echo [MiniBrain] Board: "%BOARD_FILE%"
  set BOARD_ARGS=--board "%BOARD_FILE%"
)
set "DISTILL_ARGS="
if not "%DISTILL_FILE%"=="" set DISTILL_ARGS=--distill "%DISTILL_FILE%"
set "SHUTDOWN_ARGS="
if not "%AUTO_SHUTDOWN%"=="0" set SHUTDOWN_ARGS=--auto-shutdown
start "" "http://127.0.0.1:%PORT%/"
"%RUST_BIN%" serve --model "%MODEL%" --peers "%PEERS_JSON%" %VAULT_ARGS% %BOARD_ARGS% %DISTILL_ARGS% %SHUTDOWN_ARGS% --host 127.0.0.1 --port %PORT%
