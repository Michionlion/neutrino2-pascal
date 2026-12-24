@echo off
title Neutrino-2 GPU Benchmark
cd /d "%~dp0"
"%~dp0neutrino2.exe" --bench --kv q8 --ctx 16384
echo.
pause
