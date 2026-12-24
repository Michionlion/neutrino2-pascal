@echo off
title Neutrino-2 Pascal Edition (16K Context)
cd /d "%~dp0"
echo Starting Neutrino-2 (26.4B MoE) - Pascal GTX 1060 6GB Edition...
echo On first launch, this will download the 4.51 GiB model weights from HuggingFace.
echo.
"%~dp0neutrino2.exe" --serve --kv q8 --ctx 16384 --port 8080
echo.
pause
