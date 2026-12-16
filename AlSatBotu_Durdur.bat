@echo off
chcp 65001 >nul
echo AlSatBotu (7/24 Bot ve Dashboard) durduruluyor...
powershell -NoProfile -Command "Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -like '*alsatbotu*' -and ($_.CommandLine -like '*run_bot.py*' -or $_.CommandLine -like '*streamlit_app.py*') } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }"
echo Tamamlandi! Arka plandaki bot ve dashboard kapatildi.
timeout /t 2 /nobreak >nul
