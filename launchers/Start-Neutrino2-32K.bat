@echo off
title Neutrino-2 Pascal Edition (32K Long-Context Mode)
cd /d "%~dp0"
echo Starting Neutrino-2 (26.4B MoE) in 32K Long-Context Mode (Q4 KV, ~4.75 GiB VRAM)...
echo.
"%~dp0neutrino2.exe" --serve --kv q4 --ctx 32768 --port 8080
echo.
pause
