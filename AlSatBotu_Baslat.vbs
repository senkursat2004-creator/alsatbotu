Set fso = CreateObject("Scripting.FileSystemObject")
Set sh = CreateObject("WScript.Shell")
baseDir = fso.GetParentFolderName(WScript.ScriptFullName)
sh.CurrentDirectory = baseDir

' 1. Start 7/24 virtual-wallet bot completely hidden (0 = hidden, False = don't wait)
'    PID lock inside run_bot.py prevents duplicates automatically.
botCmd = "pythonw """ & baseDir & "\scripts\run_bot.py"" --interval 300 --confidence 0.40 --trend-ema 0 --daily-max-loss 0.03"
sh.Run botCmd, 0, False

' 2. Check if Streamlit is already listening on port 8501; if not, start it hidden
checkCmd = "powershell -NoProfile -WindowStyle Hidden -Command ""if (Get-NetTCPConnection -LocalPort 8501 -State Listen -ErrorAction SilentlyContinue) { exit 0 } else { exit 1 }"""
isRunning = sh.Run(checkCmd, 0, True)

If isRunning <> 0 Then
    stCmd = "pythonw -m streamlit run """ & baseDir & "\streamlit_app.py"" --server.port 8501 --server.headless=true"
    sh.Run stCmd, 0, False
    ' Wait up to 15 seconds until port 8501 responds, then open browser
    waitCmd = "powershell -NoProfile -WindowStyle Hidden -Command ""for ($i=0; $i -lt 30; $i++) { Start-Sleep -Milliseconds 500; if (Get-NetTCPConnection -LocalPort 8501 -State Listen -ErrorAction SilentlyContinue) { break } }"""
    sh.Run waitCmd, 0, True
End If

' 3. Open dashboard in default web browser (zero CMD windows!)
sh.Run "http://localhost:8501", 1, False
