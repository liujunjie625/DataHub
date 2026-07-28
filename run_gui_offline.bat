@echo off
chcp 65001 >nul
cd /d "D:\Acode\Python work\T2S"

set HF_HUB_OFFLINE=1
set TRANSFORMERS_OFFLINE=1
set HF_ENDPOINT=https://hf-mirror.com

echo.
echo    NL2SQL Agent - Offline Mode
echo.
call D:\conda_store\envs\nl2sql\python.exe -m agent.gui
pause
