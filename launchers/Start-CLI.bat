@echo off
title Neutrino-2 Terminal Chat
cd /d "%~dp0"
"%~dp0neutrino2.exe" --cli --kv q8 --ctx 16384
echo.
pause
