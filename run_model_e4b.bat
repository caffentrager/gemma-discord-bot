@echo off
title Gemma 4 E4B server (port 8081)
cd /d E:\llama
REM 본체 GGUF 경로는 다운로드한 파일에 맞게 확인하세요.
bin_latest\llama-server.exe ^
  -m models\gemma-4-E4B-it-qat-UD-Q4_K_XL\gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf ^
  --host 127.0.0.1 --port 8081 --alias gemma-4-e4b ^
  -c 65536 --parallel 4 -fa on -ngl 99 ^
  --jinja --reasoning-format deepseek --reasoning off
pause
