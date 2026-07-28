@echo off
chcp 65001 >nul
REM ============================================================
REM NL2SQL Agent GUI - Online Mode
REM Allows downloading models from HuggingFace mirror.
REM ============================================================
cd /d "D:\Acode\Python work\agent"

set HF_ENDPOINT=https://hf-mirror.com

echo Starting NL2SQL Agent GUI (Online Mode)...
call D:\conda_store\envs\nl2sql\python.exe gui.py

pause
