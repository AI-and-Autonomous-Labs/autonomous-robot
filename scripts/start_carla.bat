@echo off
rem Start the CARLA 1.0 server on the NVIDIA GPU (see start_carla.ps1 for options).
rem   scripts\start_carla.bat                 headless, Medium quality, port 2000
rem   scripts\start_carla.bat -Window         with a 1280x720 spectator window
rem   scripts\start_carla.bat -Stop           stop the server
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0start_carla.ps1" %*
